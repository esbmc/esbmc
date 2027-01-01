/* esbmc/esbmc#14638: the inductive step dropped the goals it could not reach
   while assuming the others, so the run stopped before it covered them. */
_Bool nondet_bool(void);

int main(void)
{
  int x = 0, y = 0;
  while (nondet_bool())
  {
    if (x >= 3)
      y = 1;
    if (y)
      x = x;
    x++;
  }
  if (y == 1)
    return 1;
  return 0;
}
