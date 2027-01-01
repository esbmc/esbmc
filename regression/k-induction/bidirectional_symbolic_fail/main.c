unsigned nondet_uint(void);

int main(void)
{
  unsigned fast = nondet_uint();
  unsigned x = 0;
  do
  {
    x += 2;
    if (fast)
      x += 2;
    __ESBMC_assert(x != 20, "twenty");
  } while (x < 20);
}
