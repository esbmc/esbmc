#include <assert.h>
#include <stdio.h>

int main(void)
{
  char b[8], *p = b;
  int n = snprintf(b, sizeof b, "%d", 10);
  int digit = b[1];
  assert(digit == '0');
  n = snprintf(b, sizeof b, "%d", 11);
  digit = b[1];
  assert(digit == '1');

  n = snprintf(p, sizeof b, "%d", 12);
  b[1] = '0';
  n = snprintf(p, sizeof b, "%d", 12);
  assert(b[1] == '2');

  int count = 5;
  int next = count + 1;
  printf("abc%n", &count);
  next = count + 1;
  assert(next == 4);
  return 0;
}
