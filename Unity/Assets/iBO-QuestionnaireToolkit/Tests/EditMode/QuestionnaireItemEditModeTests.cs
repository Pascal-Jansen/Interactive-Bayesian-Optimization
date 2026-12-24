using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using NUnit.Framework;
using QuestionnaireToolkit.Scripts;
using TMPro;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.TestTools;

namespace QuestionnaireToolkit.Tests.EditMode
{
    public class QuestionnaireItemEditModeTests
    {
        private const string ExampleScene = "Assets/iBO-QuestionnaireToolkit/Samples/Scenes/BO-example-scene.unity";
        private const string Question = "How would you rate the usability?";

        private static readonly string[] Scenes = AssetDatabase
            .FindAssets("t:Scene", new[] { "Assets/iBO-QuestionnaireToolkit" })
            .Select(AssetDatabase.GUIDToAssetPath)
            .ToArray();

        private static readonly QTQuestionPageManager.QuestionItemsEnum[] QuestionTypes =
        {
            QTQuestionPageManager.QuestionItemsEnum.Slider,
            QTQuestionPageManager.QuestionItemsEnum.Dropdown,
            QTQuestionPageManager.QuestionItemsEnum.LinearScale,
            QTQuestionPageManager.QuestionItemsEnum.MultipleChoice,
            QTQuestionPageManager.QuestionItemsEnum.MultipleChoiceGrid,
            QTQuestionPageManager.QuestionItemsEnum.Checkboxes,
            QTQuestionPageManager.QuestionItemsEnum.CheckboxesGrid,
            QTQuestionPageManager.QuestionItemsEnum.TextInputShort,
            QTQuestionPageManager.QuestionItemsEnum.TextInputLong
        };

        [TearDown]
        public void CloseScene()
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene);
        }

        [OneTimeSetUp]
        public void RequireTextMeshProResources()
        {
            if (Resources.Load<TMP_Settings>("TMP Settings") == null)
                Assert.Ignore("Import the TextMesh Pro resources first: Window > TextMeshPro > Import TMP Essential Resources.");
        }

        // The items run Start in the editor as well, and grids build their cells in EditorApplication.delayCall:
        // wait until such a call has run, plus a few editor frames.
        private static IEnumerator EditorFrames()
        {
            bool delayCallRan = false;
            EditorApplication.delayCall += () => delayCallRan = true;
            double deadline = EditorApplication.timeSinceStartup + 10;
            for (int i = 0; i < 5; i += delayCallRan ? 1 : 0)
            {
                if (EditorApplication.timeSinceStartup > deadline)
                    Assert.Fail("The editor did not run its delayed calls within 10 s.");
                EditorApplication.QueuePlayerLoopUpdate();
                yield return null;
            }
        }

        private static T[] All<T>() where T : Object
        {
            return Resources.FindObjectsOfTypeAll<T>().Where(o => !EditorUtility.IsPersistent(o)).ToArray();
        }

        private static Dictionary<Object, int> OptionCounts()
        {
            var counts = new Dictionary<Object, int>();
            foreach (QTLinearScale item in All<QTLinearScale>()) counts[item] = item.options.Count;
            foreach (QTMultipleChoice item in All<QTMultipleChoice>()) counts[item] = item.options.Count;
            foreach (QTCheckboxes item in All<QTCheckboxes>()) counts[item] = item.options.Count;
            foreach (QTDropdown item in All<QTDropdown>()) counts[item] = item.options.Count;
            return counts;
        }

        private static QTQuestionPageManager OpenExamplePage()
        {
            EditorSceneManager.OpenScene(ExampleScene, OpenSceneMode.Single);
            return All<QTQuestionPageManager>().First(page => page.gameObject.activeInHierarchy && page.questionItems.Count > 0);
        }

        private static string Field(GameObject item, string field)
        {
            return item.GetComponents<MonoBehaviour>()
                .Select(component => component.GetType().GetField(field)?.GetValue(component) as string)
                .FirstOrDefault(value => value != null);
        }

        [UnityTest]
        public IEnumerator OpeningASceneAddsNoAnswerOptions([ValueSource(nameof(Scenes))] string scene)
        {
            EditorSceneManager.OpenScene(scene, OpenSceneMode.Single);
            Dictionary<Object, int> stored = OptionCounts();
            yield return EditorFrames();

            Assert.That(OptionCounts(), Is.EquivalentTo(stored));
        }

        [UnityTest]
        public IEnumerator CreatedItemsKeepHeaderAndQuestion(
            [ValueSource(nameof(QuestionTypes))] QTQuestionPageManager.QuestionItemsEnum type)
        {
            QTQuestionPageManager page = OpenExamplePage();
            yield return EditorFrames();
            page.type = type;
            page.headerName = "Comfort";
            page.question = Question;
            page.automaticFill = true;
            page.AddItem();
            GameObject item = page.questionItems.Last();
            yield return EditorFrames();

            Assert.That(Field(item, "headerName"), Is.EqualTo("Comfort"));
            Assert.That(Field(item, "question"), Is.EqualTo(Question));
            Assert.That(item.transform.GetChild(0).GetComponent<TextMeshProUGUI>().text, Is.EqualTo(Question));
            Assert.That(item.name, Is.EqualTo(type + "_Comfort"));
            page._questionnaireManager.BuildHeaderItems();
            bool grid = type == QTQuestionPageManager.QuestionItemsEnum.MultipleChoiceGrid ||
                        type == QTQuestionPageManager.QuestionItemsEnum.CheckboxesGrid;
            Assert.That(page._questionnaireManager.resultsHeaderItems, Does.Contain(grid ? "[Row 1]" : "Comfort"));
            if (type == QTQuestionPageManager.QuestionItemsEnum.LinearScale)
                Assert.That(item.GetComponent<QTLinearScale>().options.Count, Is.EqualTo(5));
        }

        [UnityTest]
        public IEnumerator AQuestionDeletedInTheHierarchyHidesNoOtherHeader()
        {
            QTQuestionPageManager page = OpenExamplePage();
            yield return EditorFrames();
            page._questionnaireManager.BuildHeaderItems();
            int before = page._questionnaireManager.resultsHeaderItems.Count;
            Object.DestroyImmediate(page.questionItems[0]);
            page._questionnaireManager.BuildHeaderItems();

            Assert.That(page._questionnaireManager.resultsHeaderItems.Count, Is.EqualTo(before - 1));
        }

        [TestCase("1,2,3", "1,2,3")]
        [TestCase("0,1,2", "2,0,1")]
        [TestCase("-1,0,1", "1,-1,0")]
        public void ReorderingNumbersOnlyDefaultValuesAnew(string values, string expected)
        {
            var item = new GameObject("LinearScale_Comfort").AddComponent<QTLinearScale>();
            foreach (string value in values.Split(','))
            {
                var option = new GameObject(value + "_Text " + value);
                option.transform.SetParent(item.transform);
                item.options.Add(option);
            }

            // The inspector list has already moved the last option to the front when it reports the change.
            GameObject moved = item.options[2];
            item.options.RemoveAt(2);
            item.options.Insert(0, moved);
            item.ReorderItems(3, 0);

            Assert.That(string.Join(",", item.options.Select(option => option.name.Split('_')[0])), Is.EqualTo(expected));
            Assert.That(moved.transform.GetSiblingIndex(), Is.EqualTo(0));
        }

        [UnityTest]
        public IEnumerator ExportAndImportKeepTheQuestionnaireInEveryLanguage([Values("en-US", "de-DE")] string culture)
        {
            QTQuestionPageManager page = OpenExamplePage();
            yield return EditorFrames();
            QTQuestionnaireManager manager = page._questionnaireManager;
            page.type = QTQuestionPageManager.QuestionItemsEnum.LinearScale;
            page.headerName = "sub_measure";
            page.question = Question;
            page.AddItem();
            page.type = QTQuestionPageManager.QuestionItemsEnum.Text;
            page.AddItem();
            TextMeshProUGUI label = page.questionItems.Last().transform.GetChild(0).GetComponent<TextMeshProUGUI>();
            label.enableAutoSizing = false;
            label.fontSize = 36.5f;
            yield return EditorFrames();
            manager.BuildHeaderItems();
            string[] headers = manager.resultsHeaderItems.ToArray();
            Color background = manager.pageBackgroundColor;

            string path = Path.GetTempFileName();
            CultureInfo previous = CultureInfo.CurrentCulture;
            try
            {
                CultureInfo.CurrentCulture = new CultureInfo(culture);
                Invoke(manager, "WriteJson", path);
                Invoke(manager, "ReadJson", path);
            }
            finally
            {
                CultureInfo.CurrentCulture = previous;
                File.Delete(path);
            }
            yield return EditorFrames();
            manager.BuildHeaderItems();

            Assert.That(manager.resultsHeaderItems, Is.EqualTo(headers));
            Assert.That(manager.pageBackgroundColor, Is.EqualTo(background));
            GameObject[] items = manager.questionPages
                .SelectMany(p => p.GetComponent<QTQuestionPageManager>().questionItems).ToArray();
            Assert.That(items.Select(item => Field(item, "question")), Does.Contain(Question));
            Assert.That(
                items.Where(item => item.CompareTag("QTText"))
                    .Select(item => item.transform.GetChild(0).GetComponent<TextMeshProUGUI>().fontSize),
                Does.Contain(36.5f));
        }

        private static void Invoke(QTQuestionnaireManager manager, string method, string path)
        {
            typeof(QTQuestionnaireManager)
                .GetMethod(method, BindingFlags.NonPublic | BindingFlags.Instance)
                .Invoke(manager, new object[] { path });
        }
    }
}
