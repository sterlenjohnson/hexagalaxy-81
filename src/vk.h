#pragma once
#include <stddef.h>
#include <stdint.h>

/* Minimal Vulkan 1.1 compute bring-up for the Adreno 840 (unified LPDDR).
 *
 * The loader (/system/lib64/libvulkan.so) and the vendor driver
 * (vulkan.adreno.so) are resolved at runtime with dlopen(); nothing links
 * against libvulkan.  The vendor driver and its vendor-only dependencies are
 * copied to app-private storage (~/.cache/fold8-vk by default) because the
 * Android linker namespace does not expose /vendor/lib64 to app processes.
 * The vendor libc++.so is never copied: the platform one is used. */

typedef struct vk_ctx vk_ctx;
typedef struct vk_buf vk_buf;
typedef struct vk_prog vk_prog;

/* Create instance + compute device.  On success dev_name (if non-NULL)
 * receives the VkPhysicalDeviceProperties::deviceName.  Returns NULL on
 * failure after printing a diagnostic. */
vk_ctx *vk_init(char *dev_name, size_t dev_name_len);
void vk_shutdown(vk_ctx *ctx);

/* Host-visible, host-coherent storage buffer (unified memory).  The map is
 * persistent for the lifetime of the buffer. */
vk_buf *vk_buf_new(vk_ctx *ctx, size_t bytes);
void *vk_buf_map(vk_buf *b);
void vk_buf_free(vk_ctx *ctx, vk_buf *b);

/* Compute pipeline from SPIR-V.  Storage buffers are bound at 0..bindings-1
 * and push_bytes of push constants are available at offset 0. */
vk_prog *vk_prog_new(vk_ctx *ctx, const uint32_t *spv, size_t spv_words,
                     uint32_t bindings, uint32_t push_bytes);
void vk_prog_free(vk_ctx *ctx, vk_prog *p);

/* Bind bufs[0..nbufs-1], push push_bytes constants and dispatch gx*gy*gz
 * workgroups.  Blocks until the GPU has finished.  Returns 0 on success. */
int vk_dispatch(vk_ctx *ctx, vk_prog *p, vk_buf **bufs, uint32_t nbufs,
                const void *push, uint32_t push_bytes,
                uint32_t gx, uint32_t gy, uint32_t gz);
