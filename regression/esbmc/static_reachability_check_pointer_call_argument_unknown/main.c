void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

struct ops
{
  void (*set)(int *);
};
static void set(int *p)
{
  *p = 1;
}
static struct ops ops = {set};

int main(void)
{
  int x = 0;
  ops.set(&x);
  if (x)
    reach_error();
  return 0;
}
