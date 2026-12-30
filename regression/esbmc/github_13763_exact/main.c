int nondet_int(void);

/* Needs b / 1 == b, which the abstraction does not know. */
int main(void)
{
  unsigned char a = 1, b = 1;
  while (nondet_int())
  {
    __ESBMC_assert(a == 1, "one");
    __ESBMC_assert((unsigned char)(b / a) == b, "unit");
    a = a / a;
    b++;
  }
  return 0;
}
