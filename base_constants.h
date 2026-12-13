#pragma once
#include <cstdint>
#include <utility>

enum class E_Workmode : uint8_t
{
	INFERENCE,
	INFERENCE_ON_TRAIN,
	TRAIN_BY_USER_EVALUATE_BY_USER,
	TRAIN_BY_USER_EVALUATE_BY_CRITIC,
	TRAIN_BY_USER_CRITIC_ONLY,
	TRAIN_BY_SELF,
};
using action_type = uint64_t;
inline constexpr int gpu_block_threads = 256,
					 img_resolution = 256,
					 base_channels = 32,
					 final_channels = 2048,
					 middle_channels_factor = 4,
					 patch_stride_shift = 2,
					 patch_stride = 1 << patch_stride_shift,
					 patch_kernel_shift = patch_stride_shift > 2 ? patch_stride_shift & ~1 : 0,
					 patch_kernel = patch_stride + patch_kernel_shift,
					 mamba_d_state = 128,
					 mamba_mimo_group_size = 32,
					 mamba_mimo_matrix_elements = mamba_mimo_group_size * mamba_mimo_group_size,
					 mambas_amount = 16,
					 dim_block_pw_bwd_gw_size = 32,
					 meta_seq_len = 32,
					 cs_channels = 4,
					 total_bits_per_element = sizeof(action_type) << 3,
					 total_bits_mouse = 34,
					 total_bits_difference = total_bits_per_element - total_bits_mouse;
inline constexpr float epsilon = 1.0f / 8192.0f,
					   fmaximum = 65504.0f,
					   fminimum = -fmaximum,
					   score_gamma = 0.999f,
					   quant_scale_max = 120.0f,
					   quant_scale_min = -quant_scale_max,
					   quant_max = 7.0f,
					   penalty_first = 0.00025f,
					   penalty_last = 0.000025f;
