// Each power-of-two group owns one system. Wider systems use a full warp
// and process successive panels. Inactive rows participate in every shuffle.
#ifdef __CUDA_ARCH__
constexpr int warp_width = 32;
const int width = threads_per_world;
const int lane = threadIdx.x % width;
const int first = threadIdx.x - lane;
const unsigned mask = (0xffffffffu >> (warp_width - width)) << first;
#ifdef SOROMOX_INDEPENDENT_BLOCK

const int begin = wp::index(blocks, block, 0);
const int stop = wp::index(blocks, block, 1);
const int n = stop - begin;
// Reverse both axes and transpose to retain unscaled rows in the
// recursive factor layout, with consecutive lanes writing adjacent rows.
auto entry = [&](int i, int j) -> double & {
    return wp::index(factors, world, stop - 1 - j, n - 1 - i);
};
auto x = [&](int i) -> double & { return wp::index(result, world, stop - 1 - i); };
// A single block owns its world status. With siblings, finish_tree_cuda
// combines their independent diagnostics after all groups have finished.
const bool sole_block = blocks.shape[0] == 1;
int code = sole_block ? wp::index(status_codes, world) : 0;
bool bad_mass = false;
for (int k = wp::index(blocks, block, 4) + lane; k < wp::index(blocks, block, 5); k += width) {
    const int site = wp::index(sources, k, 1);
    const int physical =
        dynamics.active_site_indices.shape[0] > 0 ? wp::index(dynamics.active_site_indices, site) : site;
    bad_mass |= wp::index(dynamics.masses, world, physical).mass < 0.0;
}
if (__any_sync(mask, bad_mass))
    code = invalid_input;
const bool inertia_only = dynamics.inertia_only;
{
    // Each group advances one or two rows per lane, including the last
    // incomplete tile. Preserve the order of all scalar inner products.
    constexpr int span = warp_width * rows_per_lane; // Pad rows so adjacent lanes use distinct banks.
    const int tile_width = width * rows_per_lane;
    __shared__ double tile_storage[warp_width][span + 1];
    __shared__ double pivot_storage[span];
    __shared__ double load_storage[span];
    // Pair opposite rows of the lower triangle. The two rows fit
    // side by side in a padded row. Rectangular panels use all columns.
    auto fields = [&](int i, int j, bool diagonal) -> double & {
        if (diagonal && i >= width)
            return tile_storage[first + tile_width - 1 - i][tile_width - j];
        return tile_storage[first + i][j];
    };
    auto pivots = pivot_storage + first * rows_per_lane;
    auto loads = load_storage + first * rows_per_lane;
    for (int start = 0; start < n && !code; start += tile_width) {
        const int count = min(tile_width, n - start);
        for (int base = start; base < n && !code;) {
            const bool diagonal = base == start;
            // One rectangular panel holds one row per lane.
            const int rows = min(diagonal ? tile_width : width, n - base);
            for (int i = lane; i < rows; i += width) {
                if (!inertia_only)
                    loads[i] = x(base + i);
#pragma unroll 4
                for (int j = 0; j < count && start + j <= base + i; ++j) {
                    fields(i, j, diagonal) = entry(base + i, start + j);
                }
            }
            __syncwarp(mask);
            // Stream each earlier factor column once, broadcasting across the panel.
            for (int k = 0; k < start; ++k) {
                const double inv = 1.0 / entry(k, k);
                const double a = lane < rows ? entry(base + lane, k) * inv : 0.;
                const double b = lane + width < rows ? entry(base + lane + width, k) * inv : 0.;
                for (int offset = 0; offset < count; offset += width) {
                    const double v = lane + offset < count ? entry(start + lane + offset, k) : 0.;
                    const int m = min(width, count - offset);
                    for (int r = 0; r < m; ++r) {
                        const double l = __shfl_sync(mask, v, first + r);
                        if (lane < rows && (!diagonal || offset + r <= lane))
                            fields(lane, offset + r, diagonal) -= a * l;
                        if (lane + width < rows && (!diagonal || offset + r <= lane + width))
                            fields(lane + width, offset + r, diagonal) -= b * l;
                    }
                }
            }
            __syncwarp(mask);
            // Diagonal panels own pivots. Remaining row panels reuse them.
            if (diagonal) {
                for (int j = 0; j < count; ++j) {
                    // The row owner already has its pivot in a register.
                    // Broadcast it before the load update. The barrier at the
                    // end of this column publishes all off-diagonal entries.
                    double local_pivot = 0.;
                    for (int i = lane; i < rows; i += width) {
                        if (i >= j) {
                            double v = fields(i, j, diagonal);
#pragma unroll 8
                            for (int k = 0; k < j; ++k)
                                v -= (fields(i, k, diagonal) * pivots[k]) * fields(j, k, diagonal);
                            fields(i, j, diagonal) = v;
                            if (i == j)
                                local_pivot = v;
                        }
                    }
                    const double pivot = __shfl_sync(mask, local_pivot, first + (j & (width - 1)));
                    if (!(pivot > 0.) || !isfinite(pivot)) {
                        code = singular;
                        break;
                    }
                    const double d = 1.0 / pivot;
                    if (lane == 0)
                        pivots[j] = d;
                    if (!inertia_only) {
                        double force = loads[j];
                        for (int i = lane; i < rows; i += width)
                            if (i > j)
                                loads[i] -= (fields(i, j, diagonal) * d) * force;
                    }
                    __syncwarp(mask);
                }
            } else {
                for (int j = 0; j < count; ++j) {
                    double a = lane < rows ? fields(lane, j, diagonal) : 0.;
                    for (int offset = 0; offset < j; offset += width) {
                        const double v =
                            lane + offset < j ? entry(start + j, start + lane + offset) : 0.;
                        const int m = min(width, j - offset);
                        for (int r = 0; r < m; ++r) {
                            double l = __shfl_sync(mask, v, first + r);
                            if (lane < rows)
                                a -= (fields(lane, offset + r, diagonal) * pivots[offset + r]) * l;
                        }
                    }
                    const double force = inertia_only ? 0. : x(start + j);
                    if (lane < rows) {
                        fields(lane, j, diagonal) = a;
                        if (!inertia_only)
                            loads[lane] -= (a * pivots[j]) * force;
                    }
                }
            }
            if (!code) {
                for (int i = lane; i < rows; i += width) {
#pragma unroll 4
                    for (int j = 0; j < count && start + j <= base + i; ++j)
                        entry(base + i, start + j) = fields(i, j, diagonal);
                    if (!inertia_only)
                        x(base + i) = loads[i];
                }
            }
            __syncwarp(mask);
            base += rows;
        }
    }
    // Descend through the solved panels. A single tile is still resident.
    if (!code && !inertia_only) {
        constexpr bool diagonal = true;
        for (int base = (n - 1) / tile_width * tile_width; base >= 0; base -= tile_width) {
            const int rows = min(tile_width, n - base);
            if (n > tile_width) {
                for (int i = lane; i < rows; i += width) {
                    double r = x(base + i);
                    for (int j = n - 1; j >= base + rows; --j)
                        r -= entry(j, base + i) * x(j);
                    loads[i] = r;
                    for (int j = 0; j <= i; ++j)
                        fields(i, j, diagonal) = entry(base + i, base + j);
                }
                __syncwarp(mask);
            }
            for (int k = rows - 1; k >= 0; --k) {
                const double sol = loads[k] / fields(k, k, diagonal);
                if (lane == 0)
                    x(base + k) = sol;
                if (!isfinite(sol))
                    code = invalid_input;
                for (int i = lane; i < k; i += width)
                    loads[i] -= fields(k, i, diagonal) * sol;
                __syncwarp(mask);
            }
        }
    }
}
if (!sole_block) {
    if (lane == 0)
        wp::index(block_status, block, world) = code;
    return;
}
#undef SOROMOX_INDEPENDENT_BLOCK
#else
const int n = num_dofs;
const int size = n * n;
auto entry = [&](int i, int j) -> double & { return wp::index(terms, world, i * n + j); };
auto x = [&](int i) -> double & { return wp::index(result, world, i); };
int code = wp::index(status_codes, world);
bool bad_mass = false;
for (int site = lane; site < loads.shape[0]; site += width)
    bad_mass |= wp::index(loads, site, world, loads.shape[2] - 1) < 0.0;
if (__any_sync(mask, bad_mass))
    code = invalid_input;

auto load_at = [&](int i) {
    return wp::index(packed_params, world, configuration_offset + 2 * n + i) -
           wp::index(terms, world, size + i) - wp::index(terms, world, size + n + i) -
           wp::index(terms, world, size + 2 * n + i);
};
// Pad the row stride so that a column occupies distinct shared banks.
// The storage is independent of the number of coordinates in the model.
__shared__ double storage[warp_width][warp_width + 1];
auto tile = storage + first;
for (int base = 0; base < n && !code; base += width) {
    const int i = base + lane;
    double rhs = 0.0;
    if (!inertia_only && i < n)
        rhs = load_at(i);
    for (int start = 0; start <= base && !code; start += width) {
        const int count = min(width, n - start);
        // Read the unchanged lower triangle in contiguous rows.
        for (int row = 0; row < width && base + row < n; ++row)
            if (lane < count && start + lane <= base + row)
                tile[row][lane] = entry(base + row, start + lane);
        __syncwarp(mask);
        // Subtract panels already written to the lower triangle.
        for (int k = 0; k < start; ++k) {
            double a = i < n ? entry(i, k) : 0.0;
            double b = lane < count ? entry(start + lane, k) : 0.0;
#pragma unroll 4
            for (int col = 0; col < count; ++col) {
                double l = __shfl_sync(mask, b, first + col);
                if (i < n && start + col <= i)
                    tile[lane][col] -= a * l;
            }
        }
        const bool diagonal = base == start;
        for (int col = 0; col < count; ++col) {
            const int j = start + col;
            // Form only the next column. A system fitting one panel
            // reads all previous factors from shared memory.
            double value = 0.0;
            if (i >= j && i < n) {
                value = tile[lane][col];
#pragma unroll 8
                for (int k = 0; k < col; ++k) {
                    double l = diagonal ? tile[col][k] : entry(j, start + k);
                    double a = tile[lane][k];
                    value -= a * l;
                }
            }
            double pivot = diagonal ? __shfl_sync(mask, value, first + col) : entry(j, j);
            if (!(pivot > 0.0) || !isfinite(pivot)) {
                code = singular;
                break;
            }
            double d = diagonal ? sqrt(pivot) : pivot;
            if (i >= j && i < n) {
                // The diagonal lane scales the load alongside the column.
                // A factor-only query initializes rhs to zero and discards it.
                const double normalized = (i == j ? rhs : value) / d;
                if (i == j) {
                    rhs = normalized;
                    value = d;
                } else {
                    value = normalized;
                }
                tile[lane][col] = value;
            }
            __syncwarp(mask);
            if (!inertia_only) {
                double load = diagonal ? __shfl_sync(mask, rhs, first + col) : x(j);
                if (i > j)
                    rhs -= value * load;
            }
        }
        for (int row = 0; row < width && base + row < n; ++row)
            if (lane < count && start + lane <= base + row)
                entry(base + row, start + lane) = tile[row][lane];
        __syncwarp(mask);
    }
    if (!inertia_only && i < n)
        x(i) = rhs;
    __syncwarp(mask);
}
if (!inertia_only && !code) {
    for (int base = (n - 1) / width * width; base >= 0; base -= width) {
        int i = base + lane;
        double rhs = i < n ? x(i) : 0.0;
        for (int k = n - 1; k >= base + width; --k)
            rhs -= entry(k, i) * x(k);
        for (int k = min(n, base + width) - 1; k >= base; --k) {
            if (i == k)
                rhs /= (n <= width ? tile[k][k] : entry(k, k));
            double solved = __shfl_sync(mask, rhs, first + k - base);
            if (i < k)
                rhs -= (n <= width ? tile[k][i] : entry(k, i)) * solved;
        }
        if (i < n)
            x(i) = rhs;
        __syncwarp(mask);
        if (__any_sync(mask, i < n && !isfinite(rhs)))
            code = invalid_input;
    }
}
#endif
if (lane == 0)
    wp::index(status_codes, world) = code;
if (code && !inertia_only)
    for (int i = lane; i < n; i += width)
        x(i) = NAN;
#endif
