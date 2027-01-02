<?xml version="1.0" encoding="UTF-8"?>
<!-- #7483: textual R_TRIG and F_TRIG on Btn, beside a rising contact on Btn. -->
<project xmlns="http://www.plcopen.org/xml/tc6_0200">
  <fileHeader companyName="SAFE-LD" productVersion="1.0" creationDateTime="2026-12-18"/>
  <contentHeader name="TextualTrig"/>
  <types/><instances/>
  <pous>
    <pou name="TextualTrig" pouType="program">
      <interface>
        <inputVars>
          <variable name="Btn"><type><BOOL/></type></variable>
        </inputVars>
        <outputVars>
          <variable name="Rise"><type><BOOL/></type></variable>
          <variable name="Fall"><type><BOOL/></type></variable>
          <variable name="Edge"><type><BOOL/></type></variable>
        </outputVars>
      </interface>
      <body>
        <LD>
          <rung localId="1"><block typeName="R_TRIG" instanceName="rt"><variable formalParameter="CLK">Btn</variable><variable formalParameter="Q">Rise</variable></block></rung>
          <rung localId="2"><block typeName="F_TRIG" instanceName="ft"><variable formalParameter="CLK">Btn</variable><variable formalParameter="Q">Fall</variable></block></rung>
          <rung localId="3"><contact variable="Btn" edge="rising"/><coil variable="Edge"/></rung>
        </LD>
      </body>
    </pou>
  </pous>
</project>
