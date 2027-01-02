// One CUDA warp condenses a block onto its parent boundary.
#ifdef __CUDA_ARCH__
const int group = threadIdx.x % groups;
const unsigned mask = (0xffffffffu / ((1u << groups) - 1u)) << group;
auto publish = [&](int status) {
    if (lane == 0)
        wp::index(block_status_codes, block, world) = status;
    __syncwarp(mask);
};
auto descriptor = [&](int field) { return wp::index(factors.elimination_blocks, block, field); };
const int first_source = descriptor(4);
const int end_source = descriptor(5);

// Each lane checks one source. Visit batches in source order so the first
// failing child wins, unless any child or mass reports invalid input.
int code = 0;
for (int begin = first_source; begin < end_source; begin += group_size) {
    const int item = begin + lane;
    int error = 0;
    if (item < end_source) {
        const int site = wp::index(factors.block_sources, item, 1);
        if (site < 0) {
            const int child = wp::index(factors.block_sources, item, 2);
            error = wp::index(block_status_codes, child, world);
        } else {
            const int physical = dynamics.active_site_indices.shape[0] > 0
                ? wp::index(dynamics.active_site_indices, site) : site;
            if (wp::index(dynamics.masses, world, physical).mass < 0.0)
                error = invalid_code;
        }
    }
    const unsigned failed = __ballot_sync(mask, error != 0);
    if (failed) {
        if (__any_sync(mask, error == invalid_code)) {
            code = invalid_code;
            break;
        }
        if (code == 0)
            code = __shfl_sync(mask, error, __ffs(failed) - 1);
    }
}
if (code != 0) {
    publish(code);
    return;
}

// Pack the lower triangle in this order: parent motion coordinates
// (omitted at a root), one load column, then the local coordinates. Each
// reverse pivot updates the remaining inertia and load in the same pass.
auto triangle = [](unsigned count) { return static_cast<int>(count * (count + 1) / 2); };
auto row_of = [&](int entry) {
    const int row = static_cast<int>(sqrtf(2.0f * entry + 0.25f) - 0.5f);
    // At large offsets float rounding can put the last entry in the next row.
    return row - (triangle(row) > entry);
};
const int first = descriptor(0);
const int width = descriptor(1) - first;
const bool has_parent = descriptor(2) >= 0;
const bool with_load = !dynamics.inertia_only;
const bool has_coordinate_terms = dynamics.scalar_joint_offsets.shape[0] || dynamics.impedance_entries.shape[0];
const int base = has_parent ? boundary_width + 1 : 1;
const int load = base - 1;
const int entries = triangle(width);
constexpr int extent = shared_width + boundary_width + 1;
constexpr int capacity = extent * (extent + 1) / 2;
auto boundary_column = [&](int node, int row) -> const auto& {
    if constexpr (boundary_width == 3)
        return wp::index(motion.planar_columns, world, node, row);
    else
        return wp::index(motion.motion_columns, world, node, row);
};
__shared__ double local[capacity * groups];
double* storage = local;
if (groups == 1 && width > shared_width)
    storage = &wp::index(sites.elimination_scratch, world, wp::index(sites.elimination_offsets, block));
auto value = [&](int row, int col) -> double& {
    return storage[(triangle(row) + col) * groups + group];
};

// A lane owns the same entries for all mass sites and child blocks.
// The diagonal includes armature inertia.
for (int entry = lane; entry < entries; entry += group_size) {
    const int row = row_of(entry);
    const int col = entry - triangle(row);
    const int dof = first + row;
    double inertia = has_coordinate_terms && row == col ? wp::index(dynamics.terms, world, num_dofs + dof) : 0.0;
    if (with_load && has_coordinate_terms && dynamics.dt > 0.0) {
        const int slot = 2 * num_dofs + dof * dynamics.max_block_dofs;
        inertia += wp::index(dynamics.terms, world, slot + row - col);
    }
    if (with_load && dynamics.dt > 0.0 && dynamics.material_correction_rows.shape[0]) {
        const auto bounds = wp::index(dynamics.material_correction_rows, dof);
        if (first + col >= bounds[0])
            inertia += wp::index(dynamics.material_inertia_corrections, bounds[1] + first + col - bounds[0], world);
    }
    value(base + row, base + col) = inertia;
}
for (int row = lane; row < width; row += group_size) {
    if (has_parent)
        for (int axis = 0; axis < boundary_width; ++axis)
            value(base + row, axis) = 0.0;
    const int dof = first + row;
    value(base + row, load) = with_load
        ? wp::index(packed_params, world, configuration_offset + 2 * num_dofs + dof)
            - (has_coordinate_terms ? wp::index(dynamics.terms, world, dof) : 0.0)
        : 0.0;
}
for (int entry = lane; entry < triangle(base); entry += group_size)
    storage[entry * groups + group] = 0.0;
// The lanes clearing the load row differ from those adding the boundary wrench.
__syncwarp(mask);

// Accumulate spatial terms in the same order for sites and condensed children.
auto add_boundary = [&](const auto& inertia, const auto& wrench) {
    for (int entry = lane; entry < triangle(boundary_width); entry += group_size) {
        const int row = row_of(entry);
        const int col = entry - triangle(row);
        value(row, col) += inertia.data[row][col];
    }
    if (with_load)
        for (int axis = lane; axis < boundary_width; axis += group_size)
            value(load, axis) += wrench[axis];
};

// Stream the child inertia by axis. Stage a bounded panel of momenta
// even for blocks whose triangle overflows into device storage.
__shared__ double momenta[shared_width * boundary_width * groups];
auto momentum = [&](int row, int axis) -> double& {
    return momenta[(row * boundary_width + axis) * groups + group];
};
for (int item = first_source; item < end_source; ++item) {
    const int site = wp::index(factors.block_sources, item, 1);
    if (site >= 0) {
        const auto range = wp::index(sites.ranges, site);
        const auto offsets = wp::index(sites.scratch_offsets, site);
        const int physical = dynamics.active_site_indices.shape[0] > 0
            ? wp::index(dynamics.active_site_indices, site) : site;
        const auto strain = wp::index(dynamics.site_stiffness_ranges, physical);
        for (int entry = lane; entry < entries; entry += group_size) {
            const int row = row_of(entry);
            const int col = entry - triangle(row);
            value(base + row, base + col) += wp::index(sites.inertia_triangle, range[3] + entry, world);
        }
        for (int row = lane; row < width; row += group_size) {
            if (has_parent)
                for (int axis = 0; axis < boundary_width; ++axis)
                    value(base + row, axis) += wp::index(sites.momentum, offsets[2] + row, world)[axis];
            if (with_load) {
                if (first + row >= strain[0] && first + row < strain[1])
                    value(base + row, load) -= wp::index(sites.passive_force, range[2] + first + row - strain[0], world);
                value(base + row, load) += wp::index(sites.effort, range[2] + row, world);
            }
        }
        if (has_parent)
            add_boundary(wp::index(sites.inertia, offsets[0], world),
                         wp::index(sites.wrench, offsets[0], world));
    } else {
        const int child = wp::index(factors.block_sources, item, 2);
        const int node = wp::index(factors.block_sources, item, 0);
        const auto& inertia = wp::index(factors.articulated_inertia, world, child);
        const auto& wrench = wp::index(factors.boundary_vectors, world, child);
        for (int start = 0; start < width; start += shared_width) {
            const int rows = min(width - start, shared_width);
            for (int i = lane; i < rows * boundary_width; i += group_size) {
                const int row = i / boundary_width;
                const int axis = i % boundary_width;
                const auto& column = boundary_column(node, start + row);
                double sum = inertia.data[axis][0] * column[0];
                for (int k = 1; k < boundary_width; ++k)
                    sum += inertia.data[axis][k] * column[k];
                momentum(row, axis) = sum;
            }
            __syncwarp(mask);
            for (int row = lane; row < rows; row += group_size) {
                if (has_parent)
                    for (int axis = 0; axis < boundary_width; ++axis)
                        value(base + start + row, axis) += momentum(row, axis);
                if (with_load)
                    value(base + start + row, load) += wp::dot(wrench, boundary_column(node, start + row));
            }
            // Each inertia entry keeps the same lane for every source.
            const int first_entry = triangle(start);
            const int offset = (lane + group_size - first_entry % group_size) % group_size;
            for (int entry = first_entry + offset; entry < triangle(start + rows); entry += group_size) {
                const int row = row_of(entry);
                const int col = entry - triangle(row);
                const auto& column = boundary_column(node, col);
                double sum = 0.0;
                for (int axis = 0; axis < boundary_width; ++axis)
                    sum += momentum(row - start, axis) * column[axis];
                value(base + row, base + col) += sum;
            }
            __syncwarp(mask);
        }
        if (has_parent)
            add_boundary(inertia, wrench);
    }
}

// Reverse LDL^T. Leave the pivot row unscaled for acceleration recovery
// and additional right hand sides. All lanes observe the same pivot.
__syncwarp(mask);
for (int pivot_row = base + width - 1; pivot_row >= base; --pivot_row) {
    const double pivot = value(pivot_row, pivot_row);
    if (!(pivot > 0.0) || !isfinite(pivot)) {
        publish(singular);
        return;
    }
    const double inverse = 1.0 / pivot;
    for (int entry = lane; entry < triangle(pivot_row); entry += group_size) {
        const int row = row_of(entry);
        const int col = entry - triangle(row);
        value(row, col) -= (value(pivot_row, row) * inverse) * value(pivot_row, col);
    }
    __syncwarp(mask);
}

// A root has no incoming acceleration. Solve its load before evicting
// the factored triangle. The factors remain available for further loads.
if (!has_parent && with_load) {
    for (int pivot = base; pivot < base + width; ++pivot) {
        const double x = value(pivot, load) / value(pivot, pivot);
        if (!isfinite(x)) {
            publish(invalid_code);
            return;
        }
        for (int row = pivot + 1 + lane; row < base + width; row += group_size)
            value(row, load) -= value(row, pivot) * x;
        // Every lane must read the reduced load before it is overwritten.
        __syncwarp(mask);
        if (lane == 0)
            value(pivot, load) = x;
        __syncwarp(mask);
    }
    if (lane == 0)
        wp::index(factors.boundary_vectors, world, block) = wp::vec_t<boundary_width, double>();
}
for (int entry = lane; entry < entries; entry += group_size) {
    const int row = row_of(entry);
    const int col = entry - triangle(row);
    wp::index(factors.local_ldl_factors, world, first + row, col) = value(base + row, base + col);
}
for (int row = lane; row < width; row += group_size) {
    if (has_parent)
        for (int axis = 0; axis < boundary_width; ++axis)
            wp::index(factors.inertia_coupling_columns, world, first + row)[axis] = value(base + row, axis);
    if (with_load)
        wp::index(result, world, first + row) = value(base + row, load);
}
if (has_parent) {
    auto& inertia = wp::index(factors.articulated_inertia, world, block);
    for (int entry = lane; entry < triangle(boundary_width); entry += group_size) {
        const int row = row_of(entry);
        const int col = entry - triangle(row);
        inertia.data[row][col] = value(row, col);
        if (row != col)
            inertia.data[col][row] = value(row, col);
    }
    for (int axis = lane; axis < boundary_width; axis += group_size)
        wp::index(factors.boundary_vectors, world, block)[axis] = value(load, axis);
}
publish(0);
#endif
