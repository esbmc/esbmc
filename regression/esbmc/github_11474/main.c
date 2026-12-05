#include <assert.h>

union u1 { unsigned char v; };
union u2 { unsigned char v[2]; };
struct a3 { unsigned char v[3]; };
union u3 { struct a3 v; };

int main(void)
{
  union u1 buf[6];
  union u2 w = {{1, 2}};
  *(union u2 *)buf = w;
  assert(buf[0].v == 1 && buf[1].v == 2);

  union u2 r = *(union u2 *)buf;
  assert(r.v[0] == 1 && r.v[1] == 2);

  union u3 w3 = {{{3, 4, 5}}};
  *(union u3 *)&buf[2] = w3;
  assert(buf[2].v == 3 && buf[4].v == 5);
  return 0;
}
