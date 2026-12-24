using UnityEditor;

namespace QuestionnaireToolkit.Editor
{
    /// <summary>
    /// Inspector fields that write a value only when it was edited. With several objects selected, assigning the
    /// value on every repaint would copy the texts of the first object to all others.
    /// </summary>
    internal static class QTEditorFields
    {
        public static void TextArea(SerializedProperty property)
        {
            Begin(property);
            string value = EditorGUILayout.TextArea(property.stringValue);
            if (End()) property.stringValue = value;
        }

        public static void TextField(SerializedProperty property)
        {
            Begin(property);
            string value = EditorGUILayout.TextField(property.stringValue);
            if (End()) property.stringValue = value;
        }

        public static void Toggle(SerializedProperty property)
        {
            Begin(property);
            bool value = EditorGUILayout.Toggle(property.boolValue);
            if (End()) property.boolValue = value;
        }

        public static void IntField(SerializedProperty property)
        {
            Begin(property);
            int value = EditorGUILayout.IntField(property.intValue);
            if (End()) property.intValue = value;
        }

        public static void FloatField(SerializedProperty property)
        {
            Begin(property);
            float value = EditorGUILayout.FloatField(property.floatValue);
            if (End()) property.floatValue = value;
        }

        private static void Begin(SerializedProperty property)
        {
            EditorGUI.showMixedValue = property.hasMultipleDifferentValues;
            EditorGUI.BeginChangeCheck();
        }

        private static bool End()
        {
            EditorGUI.showMixedValue = false;
            return EditorGUI.EndChangeCheck();
        }
    }
}
