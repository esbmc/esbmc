#include <stdint.h>

#ifndef BYTE_OFFSET
#  define BYTE_OFFSET 44
#endif

struct __attribute__((packed)) word
{
  uint32_t value;
};

unsigned nondet_uint(void);

int main(void)
{
  struct word buffer[12];
  unsigned offset = nondet_uint();
  __ESBMC_assume(offset == BYTE_OFFSET);
  *(struct word *)((unsigned char *)&buffer + offset) = (struct word){1};
}
