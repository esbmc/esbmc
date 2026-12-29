int nondet_int(void);

/* Needs b % 1 == 0, which the abstraction does not know. */
int main(void)
{
  unsigned char a = 1, b = 1;
  while (nondet_int())
  {
    __ESBMC_assert(a == 1, "one");
    __ESBMC_assert(b % a == 0, "no remainder");
    a = a % 2;
    b++;
  }
  return 0;
}
