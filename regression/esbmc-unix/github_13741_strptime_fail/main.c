#define _XOPEN_SOURCE 700
#include <assert.h>
#include <time.h>

int main(void)
{
  struct tm date = {0};
  const char *text = "2024-05-06";
  char *end = strptime(text, "%Y-%m-%d", &date);
  if (end)
    assert(*end != '\0');
  return 0;
}
