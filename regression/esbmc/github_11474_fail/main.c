#include <assert.h>

union u1 { unsigned char v; };
union u2 { unsigned char v[2]; };

int main(void)
{
  union u1 buf[2];
  union u2 w = {{1, 2}};
  *(union u2 *)buf = w;
  assert(buf[1].v == 1);
  return 0;
}
