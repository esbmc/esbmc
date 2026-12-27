// y goes back up whenever x goes down.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = 5, y = __VERIFIER_nondet_int();
  if (y < 0 || y > 1)
    return 0;
  while (x > 0 || y > 0)
  {
    if (x > 0)
      x--, y++;
    else
      y--, x++;
  }
  return 0;
}
