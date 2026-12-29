// Device-only compiler probe. These Clang builtins approximate the HIP
// interface for resource comparisons. Never include in a serving build.
using size_t = __SIZE_TYPE__;
using uint8_t = unsigned char;
using uint4 = unsigned __attribute__((ext_vector_type(4)));
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __forceinline__ inline __attribute__((always_inline))
#define __shared__ __attribute__((shared))
#define __launch_bounds__(x) __attribute__((amdgpu_flat_work_group_size(1,x)))
#define MAYA_USE_HIP 1
#define __HIP_PLATFORM_AMD__ 1
struct Dim { unsigned x; };
#define gridDim Dim{__builtin_amdgcn_grid_size_x()/__builtin_amdgcn_workgroup_size_x()}
#define blockDim Dim{__builtin_amdgcn_workgroup_size_x()}
#define blockIdx Dim{__builtin_amdgcn_workgroup_id_x()}
#define threadIdx Dim{__builtin_amdgcn_workitem_id_x()}
#define __threadfence() __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent")
#define __threadfence_system() __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "")
#define atomicAdd(p,x) __atomic_fetch_add(p,x,__ATOMIC_RELAXED)
#define __syncthreads() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while(0)
