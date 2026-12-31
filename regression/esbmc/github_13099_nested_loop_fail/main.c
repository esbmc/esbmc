/* A pointer keeps one row across iterations and k-steps, even where resolving
 * *pp gives another pointer each time (#13099). */
int nondet_int(void);

int main(void)
{
  int x = 1, y = 2, sum = 0;
  int *a[2] = {&x, &y};
  int *r = nondet_int() ? &x : 0;
  for (int i = 0; i < 2; i++)
  {
    int **pp = &a[i];
    sum += **pp + *r;
  }
  return sum;
}
