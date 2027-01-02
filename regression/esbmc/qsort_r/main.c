#define _GNU_SOURCE
#include <assert.h>
#include <stdlib.h>

struct order
{
  int sign;
  int calls;
};

#ifdef __APPLE__
static int compare(void *arg, const void *a, const void *b)
#else
static int compare(const void *a, const void *b, void *arg)
#endif
{
  struct order *order = arg;
  order->calls++;
  return order->sign * (*(const int *)a - *(const int *)b);
}

int main(void)
{
  int values[3] = {2, 3, 1};
  struct order order = {-1, 0};
#ifdef __APPLE__
  qsort_r(values, 3, sizeof(int), &order, compare);
#else
  qsort_r(values, 3, sizeof(int), compare, &order);
#endif
  assert(values[0] == 3 && values[1] == 2 && values[2] == 1);
  assert(order.calls >= 2);
}
