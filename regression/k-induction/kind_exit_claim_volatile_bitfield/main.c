/* --volatile-check reads busy as a cast of a nondet bit-field value. */
struct device
{
  volatile unsigned int busy : 1;
};
struct device dev;
int main(void)
{
  unsigned int x = 0;
  while (dev.busy)
    x += 2;
  __ESBMC_assert(x % 2 == 0, "x stays even");
  return 0;
}
