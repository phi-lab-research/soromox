// Each power-of-two group owns one system. Wider systems use a full warp
// and process successive panels. Inactive rows participate in every shuffle.
#ifdef __CUDA_ARCH__
constexpr int warp_width = 32;
const int width = threads_per_world;
const int lane = threadIdx.x % width;
const int first = threadIdx.x - lane;
const unsigned mask = (0xffffffffu >> (warp_width - width)) << first;
const int n = num_dofs;
const int size = n * n;
auto entry = [&](int i, int j) -> double& { return wp::index(terms, world, i*n+j); };
auto x = [&](int i) -> double& { return wp::index(result, world, i); };
int code = wp::index(status_codes, world);
bool bad_mass = false;
for (int site = lane; site < loads.shape[0]; site += width)
    bad_mass |= wp::index(loads, site, world, loads.shape[2]-1) < 0.0;
if (__any_sync(mask, bad_mass))
    code = invalid_input;

// Pad the row stride so that a column occupies distinct shared banks.
// The storage is independent of the number of coordinates in the model.
__shared__ double storage[warp_width][warp_width+1];
auto tile = storage + first;
for (int base = 0; base < n && !code; base += width) {
    const int i = base + lane;
    double rhs = 0.0;
    if (!inertia_only && i < n)
        rhs = wp::index(packed_params, world, configuration_offset+2*n+i)
            - wp::index(terms, world, size+i)
            - wp::index(terms, world, size+n+i)
            - wp::index(terms, world, size+2*n+i);
    for (int start = 0; start <= base && !code; start += width) {
        const int count = min(width, n-start);
        // Read the unchanged lower triangle in contiguous rows.
        for (int row = 0; row < width && base+row < n; ++row)
            if (lane < count && start+lane <= base+row)
                tile[row][lane] = entry(base+row, start+lane);
        __syncwarp(mask);
        // Subtract panels already written to the lower triangle.
        for (int k = 0; k < start; ++k) {
            double a = i < n ? entry(i,k) : 0.0;
            double b = lane < count ? entry(start+lane,k) : 0.0;
            for (int col = 0; col < count; ++col) {
                double l = __shfl_sync(mask,b,first+col);
                if (i < n && start+col <= i)
                    tile[lane][col] -= a*l;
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
                for (int k = 0; k < col; ++k) {
                    double l = diagonal ? tile[col][k] : entry(j,start+k);
                    value -= tile[lane][k] * l;
                }
            }
            double pivot = diagonal ? __shfl_sync(mask,value,first+col) : entry(j,j);
            if (!(pivot > 0.0) || !isfinite(pivot)) {
                code = singular;
                break;
            }
            double d = diagonal ? sqrt(pivot) : pivot;
            if (i >= j && i < n) {
                value = i == j ? d : value/d;
                tile[lane][col] = value;
            }
            __syncwarp(mask);
            if (!inertia_only) {
                if (i == j)
                    rhs /= d;
                double load = diagonal ? __shfl_sync(mask,rhs,first+col) : x(j);
                if (i > j)
                    rhs -= value*load;
            }
        }
        for (int row = 0; row < width && base+row < n; ++row)
            if (lane < count && start+lane <= base+row)
                entry(base+row,start+lane) = tile[row][lane];
        __syncwarp(mask);
    }
    if (!inertia_only && i < n)
        x(i) = rhs;
    __syncwarp(mask);
}
if (!inertia_only && !code) {
    for (int base = (n-1)/width*width; base >= 0; base -= width) {
        int i = base + lane;
        double rhs = i < n ? x(i) : 0.0;
        for (int k = n-1; k >= base+width; --k)
            rhs -= entry(k,i)*x(k);
        for (int k = min(n,base+width)-1; k >= base; --k) {
            if (i == k)
                rhs /= (n <= width ? tile[k][k] : entry(k,k));
            double solved = __shfl_sync(mask,rhs,first+k-base);
            if (i < k)
                rhs -= (n <= width ? tile[k][i] : entry(k,i))*solved;
        }
        if (i < n)
            x(i) = rhs;
        __syncwarp(mask);
        if (__any_sync(mask,i < n && !isfinite(rhs)))
            code = invalid_input;
    }
}
if (lane == 0)
    wp::index(status_codes,world) = code;
if (code && !inertia_only)
    for (int i = lane; i < n; i += width)
        x(i) = NAN;
#endif
