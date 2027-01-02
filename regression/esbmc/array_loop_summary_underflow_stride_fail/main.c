// A stride-2 loop is not summarised under an underflow check, so the body runs
// and underflows at i == 3.
#define N 100
int a[N];
int main(void)
{
  for (int i = 1; i < N; i += 2)
    a[i] = -2147483647 - i;
  return 0;
}
