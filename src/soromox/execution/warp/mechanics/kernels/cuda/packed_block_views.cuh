// Derive strides only for layouts verified by has_packed_strides.
#ifdef __CUDA_ARCH__
auto row = wp::index(rows, index);
auto vector_stride = [](auto& field) {
    field.strides[0] = sizeof(*field.data);
};
auto matrix_strides = [](auto& field) {
    field.strides[1] = sizeof(*field.data);
    field.strides[0] = field.strides[1] * field.shape[1];
};
${vector_strides}
${matrix_strides}

auto world_first = [](auto& field) {
    field.strides[0] = sizeof(*field.data);
    field.strides[2] = field.strides[0] * field.shape[0];
    field.strides[1] = field.strides[2] * field.shape[2];
};
world_first(row.factors.local_ldl_factors);
if constexpr (boundary_width == 6)
    world_first(row.motion.motion_columns);
const auto& packed_params = row.operands;
const int configuration_offset = row.configuration_offset;
const int num_dofs = row.num_dofs;
const auto& motion = row.motion;
const auto& dynamics = row.dynamics;
auto& factors = row.factors;
const auto& sites = row.sites;
auto result = row.result;
auto block_status_codes = row.block_status;
#endif
