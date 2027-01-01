#define _XOPEN_SOURCE 700
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main()
{
  char *const names[] = {"ro", "size", 0};
  char text[] = "size=4,ro,si=1";
  char *list = text;
  char *value;
  assert(getsubopt(&list, names, &value) == 1 && strcmp(value, "4") == 0);
  assert(getsubopt(&list, names, &value) == 0 && !value);
  assert(getsubopt(&list, names, &value) == -1 && strcmp(value, "si=1") == 0);
  assert(*list == 0);
}
