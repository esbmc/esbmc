/* Issue #12272: read an array of arrays back through a struct pointer. */
unsigned char nondet_uchar(void);
struct __attribute__((packed)) Pair
{
  unsigned char f1[2];
  unsigned char f2[2];
};

int main(void)
{
  struct Pair src = {{nondet_uchar(), nondet_uchar()},
                     {nondet_uchar(), nondet_uchar()}};
  unsigned char dst[2][2];
  __builtin_memcpy(dst, &src, sizeof(dst));
  struct Pair back = *(struct Pair *)&dst;
  __ESBMC_assert(
    back.f1[0] == src.f1[0] && back.f1[1] == src.f1[1] &&
      back.f2[0] == src.f2[0] && back.f2[1] == src.f2[1],
    "round trip");
  return 0;
}
