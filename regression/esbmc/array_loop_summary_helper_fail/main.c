// check() is recognised by what it does, not by its name.
extern void abort(void);
#define N 100000
int arr[N];

void check(int cond)
{
  if (!cond)
  {
    __ESBMC_assert(0, "check");
    abort();
  }
}

int main(void)
{
  for (int i = 0; i < N; i++)
    arr[i] = i + (i == 50000);
  for (int i = 0; i < N; i++)
    check(arr[i] == i);
}
