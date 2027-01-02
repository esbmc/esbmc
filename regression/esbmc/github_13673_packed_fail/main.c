int nondet_int(void);
struct __attribute__((packed, aligned(8))) S
{
  char c;
  void *p[2];
  char pad[7];
} s;
_Alignas(8) char x[8];

int main()
{
  int i = nondet_int();
  __ESBMC_assume(i >= 0 && i <= 1);
  char **c = (char **)&s + i;
  *c = &x[1]; // i == 1 writes the last byte of p[0]
  __ESBMC_assert(i == 0 || s.p[0] == 0, "p0 untouched");
  return 0;
}
