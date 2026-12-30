#define _GNU_SOURCE
#include <assert.h>
#include <string.h>

int main(void)
{
  // strcasestr ignores the case
  assert(strcasestr("xAb", "ab") == NULL);
}
