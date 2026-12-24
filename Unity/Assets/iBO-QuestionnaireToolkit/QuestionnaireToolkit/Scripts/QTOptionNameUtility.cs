using System.Collections.Generic;
using System.Globalization;
using UnityEngine;

namespace QuestionnaireToolkit.Scripts
{
    internal static class QTOptionNameUtility
    {
        public static string GetValue(string optionName)
        {
            if (string.IsNullOrEmpty(optionName))
                return string.Empty;

            int separatorIndex = optionName.IndexOf('_');
            return separatorIndex < 0 ? optionName : optionName.Substring(0, separatorIndex);
        }

        public static string GetText(string optionName)
        {
            if (string.IsNullOrEmpty(optionName))
                return string.Empty;

            int separatorIndex = optionName.IndexOf('_');
            if (separatorIndex < 0 || separatorIndex >= optionName.Length - 1)
                return string.Empty;

            return optionName.Substring(separatorIndex + 1);
        }

        public static string Compose(string value, string text)
        {
            return (value ?? string.Empty) + "_" + (text ?? string.Empty);
        }

        public static string RenameValue(string optionName, int value)
        {
            return Compose(value.ToString(CultureInfo.InvariantCulture), GetText(optionName));
        }

        /// <summary>
        /// Numbers the options 1..n in their new order. Options with values of their own (e.g. 0..6) keep them.
        /// </summary>
        public static void RenumberAfterReorder(IReadOnlyList<GameObject> options)
        {
            var values = new HashSet<string>();
            foreach (var option in options)
                values.Add(GetValue(option.name));
            for (var i = 1; i <= options.Count; i++)
            {
                if (!values.Contains(i.ToString(CultureInfo.InvariantCulture)))
                    return;
            }

            for (var i = 0; i < options.Count; i++)
                options[i].name = RenameValue(options[i].name, i + 1);
        }
    }
}
