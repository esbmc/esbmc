// The summary counts in unsigned arithmetic, which an underflow check would
// flag, so a stride-2 loop stays.
#define N 100000
int a[N];
int main(void)
{
  for (int i = 1; i < N; i += 2)
    a[i] = 1;
  return 0;
}
