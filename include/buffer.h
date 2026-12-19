#ifndef buffer_h
#define buffer_h
#include <vulkan/vulkan.h>

#define MEMORY_RAM 0
#define MEMORY_VRAM 1

typedef struct buffer {
    VkBuffer buffer;
    VkMemoryRequirements memReqs;
    VkDeviceMemory memory;
    VkBuffer stagingBuffer;
    VkDeviceMemory stagingMemory;
    void* mappedMemory;
    int64_t size;
    int memoryType;
    char name[64];
} buffer;

buffer createBuffer(VkDevice device, VkPhysicalDevice physicalDevice, void* data, int64_t size, int memoryType);
buffer createBufferNamed(VkDevice device, VkPhysicalDevice physicalDevice, void* data, int64_t size, int memoryType, const char* name);
int bufferAllocFailed(void);
const char* bufferAllocError(void);
void bufferAllocClear(void);
void bufferAllocFail(const char* message);
void bufferSetForceHost(int enabled);
int bufferForceHost(void);
void createTransferAndCopy(VkDevice device, VkQueue queue, buffer* buffers, int bufferCount);
void readBuffer(VkDevice device, VkPhysicalDevice physicalDevice, VkQueue queue, buffer buf, void* output);
void writeStaging(VkDevice device, buffer* buf, const void* data, int64_t size);
void clearStaging(VkDevice device, buffer* buf);
void releaseStaging(VkDevice device, buffer* buf);
void destroyBuffer(VkDevice device, buffer buf);
void bufferMemoryTotals(int64_t* deviceLocal, int64_t* hostVisible);
typedef struct buffer_copy_range {
    buffer* src;
    int64_t srcOffset;
    buffer* dst;
    int64_t dstOffset;
    int64_t size;
} buffer_copy_range;

typedef struct buffer_swap_range {
    buffer* a;
    int64_t aOffset;
    buffer* b;
    int64_t bOffset;
    int64_t size;
} buffer_swap_range;

void bufferCopyRanges(VkDevice device, VkQueue queue, const buffer_copy_range* ranges, int count);
int bufferSwapRangesBatch(VkDevice device, VkPhysicalDevice physicalDevice, VkQueue queue, const buffer_swap_range* swaps, int count);

#endif
