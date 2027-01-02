void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}

int nondet_int(void);
struct dev
{
  int id;
  int reg;
};
struct dev *get(void);
static int lock = 1;

static int read_reg(void)
{
  return nondet_int();
}

static int read_below(struct dev *d, int n)
{
  if (n > 0)
    d->reg = read_below(d, n - 1);
  return nondet_int();
}

int main(void)
{
  struct dev *d = get();
  d->reg = read_reg();
  (void)read_below(d, 2);
  // The address of lock is never taken, so neither store changes it.
  if (lock != 1)
    reach_error();
  return 0;
}
