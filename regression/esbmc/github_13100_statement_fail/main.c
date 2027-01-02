/* The NULL dereference at i == 2 fails at k = 3. The forward condition must
   leave that check out, or no k ever closes the run (#13100). */
int main(void)
{
  int x = 1;
  int *p = &x;
  for (int i = 0; i < 3; i++)
  {
    if (i == 2)
      p = 0;
    int v = *p;
  }
  return 0;
}
