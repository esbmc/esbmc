#include <assert.h>
#include <stdlib.h>
#include <string.h>

void free_sized(void *ptr, size_t size);
void free_aligned_sized(void *ptr, size_t alignment, size_t size);
void *memset_explicit(void *s, int c, size_t n);

int main(void)
{
  char *key = malloc(4);
  int *aligned = aligned_alloc(16, 32);
  if (key)
  {
    key[3] = 'k';
    memset_explicit(key, 0, 4);
    assert(key[3] == 0);
  }
  free_sized(key, 4);
  free_aligned_sized(aligned, 16, 32);
  free_sized(NULL, 8);
}
