#include <vulkan/vulkan.h>
#include <windows.h>
#include "device.h"
#include "buffer.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

static int allocateFromAnyType(VkDevice device, VkPhysicalDevice physicalDevice, VkBuffer buffer, VkMemoryRequirements memReqs, VkMemoryPropertyFlags properties, VkDeviceMemory* memory, int* usedType) {
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);
    int order[VK_MAX_MEMORY_TYPES];
    int count = 0;
    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if (!(memReqs.memoryTypeBits & (1u << i))) continue;
        if ((memProperties.memoryTypes[i].propertyFlags & properties) != properties) continue;
        order[count++] = (int)i;
    }
    for (int a = 0; a < count; a++) {
        for (int b = a + 1; b < count; b++) {
            uint32_t ha = memProperties.memoryTypes[order[a]].heapIndex;
            uint32_t hb = memProperties.memoryTypes[order[b]].heapIndex;
            if (memProperties.memoryHeaps[hb].size > memProperties.memoryHeaps[ha].size) {
                int t = order[a];
                order[a] = order[b];
                order[b] = t;
            }
        }
    }
    for (int a = 0; a < count; a++) {
        uint32_t i = (uint32_t)order[a];
        VkMemoryAllocateInfo allocInfo = {0};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memReqs.size;
        allocInfo.memoryTypeIndex = i;
        VkResult r = vkAllocateMemory(device, &allocInfo, NULL, memory);
        if (r == VK_SUCCESS) {
            vkBindBufferMemory(device, buffer, *memory, 0);
            if (usedType != NULL) *usedType = (int)i;
            return 0;
        }
        if (getenv("PUMICE_ALLOC_DEBUG") != NULL) {
            MEMORYSTATUSEX ms;
            ms.dwLength = sizeof(ms);
            GlobalMemoryStatusEx(&ms);
            fprintf(stderr, "[alloc] type %u heap %u size %.1fMB failed r=%d physAvail=%.0fMB\n", i,
                    memProperties.memoryTypes[i].heapIndex, (double)memReqs.size / (1024.0 * 1024.0), (int)r,
                    (double)ms.ullAvailPhys / (1024.0 * 1024.0));
        }
    }
    return -1;
}

static int64_t g_deviceLocalBytes = 0;
static int64_t g_hostVisibleBytes = 0;
static int g_forceHost = 0;

void bufferSetForceHost(int enabled) {
    g_forceHost = enabled ? 1 : 0;
}

int bufferForceHost(void) {
    return g_forceHost;
}

static int g_allocFailed = 0;
static char g_allocError[256] = {0};

void bufferAllocClear(void) {
    g_allocFailed = 0;
    g_allocError[0] = '\0';
}

int bufferAllocFailed(void) {
    return g_allocFailed;
}

const char* bufferAllocError(void) {
    return g_allocError;
}

void bufferAllocFail(const char* message) {
    if (g_allocFailed) return;
    g_allocFailed = 1;
    snprintf(g_allocError, sizeof(g_allocError), "%s", message);
}

void bufferMemoryTotals(int64_t* deviceLocal, int64_t* hostVisible) {
    if (deviceLocal != NULL) *deviceLocal = g_deviceLocalBytes;
    if (hostVisible != NULL) *hostVisible = g_hostVisibleBytes;
}

static int allocateBufferMemory(VkDevice device, VkPhysicalDevice physicalDevice, VkBuffer buffer, VkMemoryRequirements memReqs, VkMemoryPropertyFlags properties, VkDeviceMemory* memory, const char* name) {
    int isDev = (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    if (allocateFromAnyType(device, physicalDevice, buffer, memReqs, properties, memory, NULL) != 0) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "out of %s memory: failed to allocate '%s' (%.2f MB) | device_local=%.2f MB host_visible=%.2f MB",
                 isDev ? "GPU" : "host", name ? name : "(unnamed)",
                 (double)memReqs.size / (1024.0 * 1024.0),
                 (double)g_deviceLocalBytes / (1024.0 * 1024.0),
                 (double)g_hostVisibleBytes / (1024.0 * 1024.0));
        bufferAllocFail(msg);
        return -1;
    }
    if (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
        g_deviceLocalBytes += memReqs.size;
    } else if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        g_hostVisibleBytes += memReqs.size;
    }
    return 0;
}

buffer createBuffer(VkDevice device, VkPhysicalDevice physicalDevice, void* data, int64_t size, int memoryType) {
    return createBufferNamed(device, physicalDevice, data, size, memoryType, NULL);
}

buffer createBufferNamed(VkDevice device, VkPhysicalDevice physicalDevice, void* data, int64_t size, int memoryType, const char* name) {
    buffer buf = {0};
    if (memoryType == MEMORY_VRAM && g_forceHost) memoryType = MEMORY_RAM;
    buf.memoryType = memoryType;
    buf.size = size;
    if (name) {
        snprintf(buf.name, sizeof(buf.name), "%s", name);
    }
    if (g_allocFailed) return buf;
    if (data == NULL && size > 0) {
        char msg[256];
        snprintf(msg, sizeof(msg), "out of host memory: could not stage '%s' (%.2f MB)",
                 name ? name : "(unnamed)", (double)size / (1024.0 * 1024.0));
        bufferAllocFail(msg);
        return buf;
    }

    VkBufferCreateInfo bufferInfo = {0};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bufferInfo, NULL, &buf.buffer) != VK_SUCCESS) {
        bufferAllocFail("out of GPU memory: vkCreateBuffer failed");
        return buf;
    }
    vkGetBufferMemoryRequirements(device, buf.buffer, &buf.memReqs);

    if (memoryType == MEMORY_RAM) {
        if (allocateBufferMemory(device, physicalDevice, buf.buffer, buf.memReqs, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &buf.memory, name) != 0) {
            vkDestroyBuffer(device, buf.buffer, NULL);
            buf.buffer = VK_NULL_HANDLE;
            return buf;
        }
        void* mappedMemory = NULL;
        vkMapMemory(device, buf.memory, 0, size, 0, &mappedMemory);
        memcpy(mappedMemory, data, size);
        buf.mappedMemory = mappedMemory;
    } else {
        VkBufferCreateInfo stagingInfo = {0};
        stagingInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        stagingInfo.size = size;
        stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &stagingInfo, NULL, &buf.stagingBuffer) != VK_SUCCESS) {
            vkDestroyBuffer(device, buf.buffer, NULL);
            buf.buffer = VK_NULL_HANDLE;
            bufferAllocFail("out of GPU memory: vkCreateBuffer failed");
            return buf;
        }
        VkMemoryRequirements stagingMemReqs;
        vkGetBufferMemoryRequirements(device, buf.stagingBuffer, &stagingMemReqs);
        if (allocateBufferMemory(device, physicalDevice, buf.stagingBuffer, stagingMemReqs, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &buf.stagingMemory, name) != 0) {
            vkDestroyBuffer(device, buf.stagingBuffer, NULL);
            vkDestroyBuffer(device, buf.buffer, NULL);
            buf.stagingBuffer = VK_NULL_HANDLE;
            buf.buffer = VK_NULL_HANDLE;
            return buf;
        }
        void* mappedMemory = NULL;
        vkMapMemory(device, buf.stagingMemory, 0, size, 0, &mappedMemory);
        memcpy(mappedMemory, data, size);
        vkUnmapMemory(device, buf.stagingMemory);

        if (allocateBufferMemory(device, physicalDevice, buf.buffer, buf.memReqs, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &buf.memory, name) != 0) {
            vkDestroyBuffer(device, buf.stagingBuffer, NULL);
            vkFreeMemory(device, buf.stagingMemory, NULL);
            vkDestroyBuffer(device, buf.buffer, NULL);
            buf.stagingBuffer = VK_NULL_HANDLE;
            buf.stagingMemory = VK_NULL_HANDLE;
            buf.buffer = VK_NULL_HANDLE;
            return buf;
        }
    }

    return buf;
}

void createTransferAndCopy(VkDevice device, VkQueue queue, buffer* buffers, int bufferCount) {
    VkCommandPoolCreateInfo poolInfo = {0};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = 0;
    VkCommandPool transferPool;
    vkCreateCommandPool(device, &poolInfo, NULL, &transferPool);

    VkCommandBufferAllocateInfo allocInfo = {0};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = transferPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer transferCmd;
    vkAllocateCommandBuffers(device, &allocInfo, &transferCmd);

    VkCommandBufferBeginInfo beginInfo = {0};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(transferCmd, &beginInfo);

    for (int i = 0; i < bufferCount; i++) {
        if (buffers[i].memoryType == MEMORY_VRAM && buffers[i].stagingBuffer != VK_NULL_HANDLE) {
            VkBufferCopy copyRegion = {0};
            copyRegion.size = buffers[i].size;
            vkCmdCopyBuffer(transferCmd, buffers[i].stagingBuffer, buffers[i].buffer, 1, &copyRegion);
        }
    }

    vkEndCommandBuffer(transferCmd);

    VkSubmitInfo submitInfo = {0};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &transferCmd;
    vkQueueSubmit(queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);

    vkDestroyCommandPool(device, transferPool, NULL);
}

void destroyBuffer(VkDevice device, buffer buf) {
    if (buf.buffer == VK_NULL_HANDLE) return;
    if (buf.stagingBuffer != VK_NULL_HANDLE) {
        VkMemoryRequirements reqs;
        vkGetBufferMemoryRequirements(device, buf.stagingBuffer, &reqs);
        g_hostVisibleBytes -= (int64_t)reqs.size;
        vkDestroyBuffer(device, buf.stagingBuffer, NULL);
        vkFreeMemory(device, buf.stagingMemory, NULL);
    }
    if (buf.mappedMemory != NULL) {
        vkUnmapMemory(device, buf.memory);
    }
    VkMemoryRequirements reqs;
    vkGetBufferMemoryRequirements(device, buf.buffer, &reqs);
    if (buf.memoryType == MEMORY_RAM) g_hostVisibleBytes -= (int64_t)reqs.size;
    else g_deviceLocalBytes -= (int64_t)reqs.size;
    vkDestroyBuffer(device, buf.buffer, NULL);
    vkFreeMemory(device, buf.memory, NULL);
}

void writeStaging(VkDevice device, buffer* buf, const void* data, int64_t size) {
    if (buf->stagingMemory == VK_NULL_HANDLE) return;
    void* mapped;
    vkMapMemory(device, buf->stagingMemory, 0, size, 0, &mapped);
    memcpy(mapped, data, (size_t)size);
    vkUnmapMemory(device, buf->stagingMemory);
}

void clearStaging(VkDevice device, buffer* buf) {
    if (buf->stagingMemory == VK_NULL_HANDLE) return;
    void* mapped;
    vkMapMemory(device, buf->stagingMemory, 0, buf->size, 0, &mapped);
    memset(mapped, 0, (size_t)buf->size);
    vkUnmapMemory(device, buf->stagingMemory);
}

void releaseStaging(VkDevice device, buffer* buf) {
    if (buf->stagingBuffer != VK_NULL_HANDLE) {
        VkMemoryRequirements reqs;
        vkGetBufferMemoryRequirements(device, buf->stagingBuffer, &reqs);
        g_hostVisibleBytes -= (int64_t)reqs.size;
        vkDestroyBuffer(device, buf->stagingBuffer, NULL);
        vkFreeMemory(device, buf->stagingMemory, NULL);
        buf->stagingBuffer = VK_NULL_HANDLE;
        buf->stagingMemory = VK_NULL_HANDLE;
    }
}

void readBuffer(VkDevice device, VkPhysicalDevice physicalDevice, VkQueue queue, buffer buf, void* output) {
    if (buf.mappedMemory != NULL) {
        memcpy(output, buf.mappedMemory, buf.size);
    } else {
        VkBufferCreateInfo stagingInfo = {0};
        stagingInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        stagingInfo.size = buf.size;
        stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VkBuffer staging;
        vkCreateBuffer(device, &stagingInfo, NULL, &staging);
        VkMemoryRequirements memReqs;
        vkGetBufferMemoryRequirements(device, staging, &memReqs);
        VkPhysicalDeviceMemoryProperties memProperties;
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);
        uint32_t memType;
        for (memType = 0; memType < memProperties.memoryTypeCount; memType++) {
            if ((memReqs.memoryTypeBits & (1 << memType)) && (memProperties.memoryTypes[memType].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))) break;
        }
        VkMemoryAllocateInfo allocInfo = {0};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memReqs.size;
        allocInfo.memoryTypeIndex = memType;
        VkDeviceMemory stagingMem;
        vkAllocateMemory(device, &allocInfo, NULL, &stagingMem);
        vkBindBufferMemory(device, staging, stagingMem, 0);
        VkCommandBufferBeginInfo beginInfo = {0};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkCommandPool pool;
        VkCommandPoolCreateInfo poolInfo = {0};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = 0;
        vkCreateCommandPool(device, &poolInfo, NULL, &pool);
        VkCommandBuffer cmd;
        VkCommandBufferAllocateInfo allocInfoCmd = {0};
        allocInfoCmd.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfoCmd.commandPool = pool;
        allocInfoCmd.commandBufferCount = 1;
        vkAllocateCommandBuffers(device, &allocInfoCmd, &cmd);
        vkBeginCommandBuffer(cmd, &beginInfo);
        VkBufferCopy copyRegion = {0};
        copyRegion.size = buf.size;
        vkCmdCopyBuffer(cmd, buf.buffer, staging, 1, &copyRegion);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo submitInfo = {0};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        vkDestroyCommandPool(device, pool, NULL);
        void* mapped;
        vkMapMemory(device, stagingMem, 0, buf.size, 0, &mapped);
        memcpy(output, mapped, buf.size);
        vkUnmapMemory(device, stagingMem);
        vkDestroyBuffer(device, staging, NULL);
        vkFreeMemory(device, stagingMem, NULL);
    }
}

static VkCommandBuffer beginTransfer(VkDevice device, VkCommandPool* pool) {
    VkCommandPoolCreateInfo poolInfo = {0};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = 0;
    vkCreateCommandPool(device, &poolInfo, NULL, pool);
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = *pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(device, &ai, &cmd);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}

static void endTransfer(VkDevice device, VkQueue queue, VkCommandPool pool, VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    vkDestroyCommandPool(device, pool, NULL);
}

static VkBuffer makeTempBuffer(VkDevice device, VkPhysicalDevice physicalDevice, int64_t size, VkDeviceMemory* mem, VkMemoryRequirements* reqs) {
    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = (VkDeviceSize)size;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(device, &bi, NULL, &buf) != VK_SUCCESS) return VK_NULL_HANDLE;
    vkGetBufferMemoryRequirements(device, buf, reqs);
    VkMemoryAllocateInfo ai = {0};
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &props);
    uint32_t type = UINT32_MAX;
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
        if ((reqs->memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want) {
            type = i;
            break;
        }
    }
    if (type == UINT32_MAX) {
        vkDestroyBuffer(device, buf, NULL);
        return VK_NULL_HANDLE;
    }
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = reqs->size;
    ai.memoryTypeIndex = type;
    if (vkAllocateMemory(device, &ai, NULL, mem) != VK_SUCCESS) {
        vkDestroyBuffer(device, buf, NULL);
        return VK_NULL_HANDLE;
    }
    vkBindBufferMemory(device, buf, *mem, 0);
    return buf;
}

void bufferCopyRanges(VkDevice device, VkQueue queue, const buffer_copy_range* ranges, int count) {
    int valid = 0;
    for (int i = 0; i < count; i++) {
        if (ranges[i].size > 0 && ranges[i].src != NULL && ranges[i].dst != NULL &&
            ranges[i].src->buffer != VK_NULL_HANDLE && ranges[i].dst->buffer != VK_NULL_HANDLE) valid++;
    }
    if (valid == 0) return;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = beginTransfer(device, &pool);
    for (int i = 0; i < count; i++) {
        if (ranges[i].size <= 0 || ranges[i].src == NULL || ranges[i].dst == NULL ||
            ranges[i].src->buffer == VK_NULL_HANDLE || ranges[i].dst->buffer == VK_NULL_HANDLE) continue;
        VkBufferCopy region = {0};
        region.srcOffset = (VkDeviceSize)ranges[i].srcOffset;
        region.dstOffset = (VkDeviceSize)ranges[i].dstOffset;
        region.size = (VkDeviceSize)ranges[i].size;
        vkCmdCopyBuffer(cmd, ranges[i].src->buffer, ranges[i].dst->buffer, 1, &region);
    }
    endTransfer(device, queue, pool, cmd);
}

int bufferSwapRangesBatch(VkDevice device, VkPhysicalDevice physicalDevice, VkQueue queue, const buffer_swap_range* swaps, int count) {
    int64_t total = 0;
    int valid = 0;
    for (int i = 0; i < count; i++) {
        if (swaps[i].size <= 0 || swaps[i].a == NULL || swaps[i].b == NULL ||
            swaps[i].a->buffer == VK_NULL_HANDLE || swaps[i].b->buffer == VK_NULL_HANDLE) continue;
        total += swaps[i].size;
        valid++;
    }
    if (valid == 0) return 1;
    VkMemoryRequirements reqs;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBuffer tmp = makeTempBuffer(device, physicalDevice, total, &mem, &reqs);
    if (tmp == VK_NULL_HANDLE) return 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = beginTransfer(device, &pool);
    int64_t tmpOff = 0;
    for (int i = 0; i < count; i++) {
        if (swaps[i].size <= 0 || swaps[i].a == NULL || swaps[i].b == NULL ||
            swaps[i].a->buffer == VK_NULL_HANDLE || swaps[i].b->buffer == VK_NULL_HANDLE) continue;
        VkBufferCopy region = {0};
        region.srcOffset = (VkDeviceSize)swaps[i].aOffset;
        region.dstOffset = (VkDeviceSize)tmpOff;
        region.size = (VkDeviceSize)swaps[i].size;
        vkCmdCopyBuffer(cmd, swaps[i].a->buffer, tmp, 1, &region);
        tmpOff += swaps[i].size;
    }
    VkMemoryBarrier mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    for (int i = 0; i < count; i++) {
        if (swaps[i].size <= 0 || swaps[i].a == NULL || swaps[i].b == NULL ||
            swaps[i].a->buffer == VK_NULL_HANDLE || swaps[i].b->buffer == VK_NULL_HANDLE) continue;
        VkBufferCopy region = {0};
        region.srcOffset = (VkDeviceSize)swaps[i].bOffset;
        region.dstOffset = (VkDeviceSize)swaps[i].aOffset;
        region.size = (VkDeviceSize)swaps[i].size;
        vkCmdCopyBuffer(cmd, swaps[i].b->buffer, swaps[i].a->buffer, 1, &region);
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    tmpOff = 0;
    for (int i = 0; i < count; i++) {
        if (swaps[i].size <= 0 || swaps[i].a == NULL || swaps[i].b == NULL ||
            swaps[i].a->buffer == VK_NULL_HANDLE || swaps[i].b->buffer == VK_NULL_HANDLE) continue;
        VkBufferCopy region = {0};
        region.srcOffset = (VkDeviceSize)tmpOff;
        region.dstOffset = (VkDeviceSize)swaps[i].bOffset;
        region.size = (VkDeviceSize)swaps[i].size;
        vkCmdCopyBuffer(cmd, tmp, swaps[i].b->buffer, 1, &region);
        tmpOff += swaps[i].size;
    }
    endTransfer(device, queue, pool, cmd);
    vkDestroyBuffer(device, tmp, NULL);
    vkFreeMemory(device, mem, NULL);
    return 1;
}
