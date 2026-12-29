#include <assert.h>
int main(void) {
  float src[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float dst[4];
  unsigned char *d = (unsigned char *)dst, *s = (unsigned char *)src;
  for (int i = 0; i < 16; i++) d[i] = s[i];
  assert(dst[0] == 1.0f && dst[3] == 5.0f);
  return 0;
}
