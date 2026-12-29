/* GitHub #13349: the check of the model's answer finds the null dereference
 * first, and the run that gives the verdict must report it too. */
int main(void)
{
  int i = 0;
  int *p = (int *)0;
  *p = 1;
  while (i < 100000)
    i++;
  return 0;
}
