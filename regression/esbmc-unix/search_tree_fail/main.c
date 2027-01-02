#include <search.h>
#include <stddef.h>

int compare(const void *a, const void *b)
{
  return *(const int *)a - *(const int *)b;
}

int main(void)
{
  int value = 1;
  void *root = NULL;
  int **node = tsearch(&value, &root, compare);
  tdelete(&value, &root, compare);
  return **node;
}
