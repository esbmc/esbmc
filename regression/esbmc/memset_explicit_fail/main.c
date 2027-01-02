#include <assert.h>
#include <stdlib.h>
#include <string.h>

void free_sized(void *ptr, size_t size);
void free_aligned_sized(void *ptr, size_t alignment, size_t size);
void *memset_explicit(void *s, int c, size_t n);

int main(void)
{
  char key[4] = "abc";
  memset_explicit(key, 0, sizeof(key));
  assert(key[0] == 'a');
}
