int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  if (x == 0x40000001)
    if ((x << 2) == 4)
      __ESBMC_assert(0, "reached when the high bits are dropped");
  return 0;
}
