/* On x86 an unnamed bit-field does not raise its record's alignment, so this
 * one can be read at any offset. */
struct bits
{
  char a;
  int : 20;
};

unsigned nondet_uint(void);

int main(void)
{
  short buf[8] = {0};
  unsigned i = nondet_uint();
  __ESBMC_assume(i <= sizeof(buf) - sizeof(struct bits));
  ((char *)buf)[i] = 7;
  struct bits b = *(struct bits *)((char *)buf + i);
  __ESBMC_assert(_Alignof(struct bits) == 1, "alignment");
  __ESBMC_assert(b.a == 7, "value");
  return 0;
}
