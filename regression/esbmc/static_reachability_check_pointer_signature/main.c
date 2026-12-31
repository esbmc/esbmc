void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static int locked = 0;
static void lock(void)
{
  if (locked)
    reach_error();
  locked = 1;
}
static void unlock(void)
{
  locked = 0;
}
static int open(int *file)
{
  lock();
  unlock();
  return 0;
}
static int read(int reg, int len)
{
  return nondet_int();
}

int (*open_op)(int *) = open;
int (*read_op)(int, int) = read;

int main(void)
{
  while (nondet_int())
  {
    open_op(0);
    lock();
    read_op(1, 2);
    unlock();
  }
  return 0;
}
