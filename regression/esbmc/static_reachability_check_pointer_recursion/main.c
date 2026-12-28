void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static int calls;
static void (*callback)(int);

static void run(int depth)
{
  if (nondet_int())
    return;
  callback(depth + 1);
  if (calls > 1)
    reach_error();
  calls = 1;
}

int main(void)
{
  callback = run;
  run(0);
  return 0;
}
