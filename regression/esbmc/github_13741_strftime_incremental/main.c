#include <stdio.h>
#include <time.h>

int main(void)
{
  char text[256];
  time_t start = 0;
  if (strftime(text, sizeof text, "%c", gmtime(&start)))
    puts(text);
  return 0;
}
