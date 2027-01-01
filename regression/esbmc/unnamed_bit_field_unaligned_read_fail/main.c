/* A named bit-field raises its record's alignment to that of its type. */
struct bits
{
  char a;
  int f : 20;
};

unsigned nondet_uint(void);

int main(void)
{
  short buf[8] = {0};
  unsigned i = nondet_uint();
  __ESBMC_assume(i <= sizeof(buf) - sizeof(struct bits));
  struct bits b = *(struct bits *)((char *)buf + i);
  __ESBMC_assert(b.a == 0, "value");
  return 0;
}
