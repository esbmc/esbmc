int nondet_int(void);

int main(void)
{
  int set = nondet_int(), more = nondet_int();
  int x, y, i;
  int a[2] = {1, 2};
  int *p = a;
  if (set)
  {
    i = 1;
    if (more)
      x = 1;
    else
      y = 1;
  }

  int r = set && (more && x);
  r += set && (more ? x : 0);
  r += set && (more ? 0 : y);
  r += set && a[i];
  r += set && p[i];
  int *q = set ? &a[i] : a;
  return r + *q;
}
