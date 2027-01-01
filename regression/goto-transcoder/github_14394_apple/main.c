/* https://github.com/esbmc/esbmc/issues/14394
 * macOS expands errno to (*__error()).
 * goto-cc main.c -o main.goto */
extern int *__error(void);

int main(void)
{
  *__error() = 5;
  __CPROVER_assert(*__error() == 5, "errno holds its last value");
  return 0;
}
