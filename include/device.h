#ifndef device_h
#define device_h
#include <vulkan/vulkan.h>

typedef struct device {
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDevice physicalDevice;
    int coopMatrix;
    uint32_t subgroupSize;
} device;

device createDevice();
void destroyDevice(device dev);
void dumpMemoryInfo(VkPhysicalDevice physicalDevice);

#endif
