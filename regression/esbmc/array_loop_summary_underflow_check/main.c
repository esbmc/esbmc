// The summary removes the loop body, so goto_check must still see one checked
// iteration: the subtraction underflows from i == 2 on.
#define N 100
int a[N];
int main(void)
{
  for (int i = 0; i < N; i++)
    a[i] = -2147483647 - i;
  return 0;
}
