// The ways SV-COMP programs write an assertion helper.
extern void abort(void);
#define N 100000
int arr[N];

void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}

void log_error(void)
{
}

void calls_error(int cond)
{
  if (!(cond))
  {
    log_error();
    reach_error();
    abort();
  }
}

void does_not_abort(int cond)
{
  if (!cond)
    reach_error();
}

void compares(int cond)
{
  if (cond == 0)
  {
    reach_error();
    abort();
  }
}

void compares_not(int cond)
{
  if (!(cond != 0))
  {
    reach_error();
    abort();
  }
}

void asserts(int cond)
{
  __ESBMC_assert(cond, "cond");
}

int main(void)
{
  for (int i = 0; i < N; i++)
    arr[i] = i;
  for (int i = 0; i < N; i++)
    calls_error(arr[i] == i);
  for (int i = 0; i < N; i++)
    does_not_abort(arr[i] == i);
  for (int i = 0; i < N; i++)
    compares(arr[i] == i);
  for (int i = 0; i < N; i++)
    compares_not(arr[i] == i);
  for (int i = 0; i < N; i++)
    asserts(arr[i] != 7);
}
