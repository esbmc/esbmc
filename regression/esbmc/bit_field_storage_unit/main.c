#include <assert.h>

struct a
{
  int x : 24;
  int y : 24;
  int z : 16;
};

struct b
{
  int x : 9;
  char y;
  unsigned z : 24;
};

struct __attribute__((packed)) c
{
  int x : 24;
  int y : 24;
  int z : 16;
};

#pragma pack(push, 2)
struct d
{
  int x : 24;
  int y : 24;
};
#pragma pack(pop)

int main(void)
{
  // y and z do not fit in the int that holds the member before
  struct a v[2] = {{1, 2, 3}, {4, 5, 6}};
  unsigned char *p = (unsigned char *)v;
  assert(sizeof(struct a) == 12);
  assert(p[0] == 1 && p[4] == 2 && p[8] == 3);
  assert(p[12] == 4 && p[16] == 5 && p[20] == 6);

  // z starts at byte 4, so the access is aligned
  struct b w = {0}, *q = &w;
  q->z = 7;
  assert(((unsigned char *)&w)[4] == 7);

  // these attributes let a bit-field cross the boundary
  struct c u = {1, 2, 3};
  p = (unsigned char *)&u;
  assert(p[0] == 1 && p[3] == 2 && p[6] == 3);

  struct d t = {1, 2};
  p = (unsigned char *)&t;
  assert(p[0] == 1 && p[3] == 2);
}
