/* Only r may be NULL, and the report has to say so (#13099). */
int nondet_int(void);

int main(void)
{
  int x = 1;
  int *p = &x;
  int *r = nondet_int() ? &x : 0;
  return *p + *r;
}
