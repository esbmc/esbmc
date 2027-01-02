#include <assert.h>
#include <stdlib.h>
#include <string.h>

void free_sized(void *ptr, size_t size);
void free_aligned_sized(void *ptr, size_t alignment, size_t size);
void *memset_explicit(void *s, int c, size_t n);

int main(void)
{
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  *p = 1;
  free_sized(p, sizeof(int));
  return *p;
}
