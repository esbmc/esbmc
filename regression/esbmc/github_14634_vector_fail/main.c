#include <assert.h>
#include <string.h>

typedef float v4 __attribute__((vector_size(16)));

int main(void)
{
  v4 a = {1, 2, 3, 4}, b = {5, 6, 7, 8};
  memcpy((char *)&b + 4, (char *)&a + 4, 8);
  assert(b[3] == 4);
}
